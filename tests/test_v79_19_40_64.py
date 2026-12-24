"""79.19.40.64: the VALUTAZIONE check reads its section as the opinion sections it (no switch; with PLAN_ASSESSED on), a
note's general-part article is the accused's «linea difensiva» (NOTE_DEFENCE_GENERAL), the notes one fact call judges
are a setting (NOTES_PER_CALL). Invented notes and invented cases only: no real note, no case tried before, no graph, no
model."""
import json
import re
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.rag import distinction_notes as DN
from src.rag import line_step as LS
from src.rag import must_use as MU
from src.rag import run_record as RR
from src.rag import secondary_argued as SA
from src.rag import writer_plan as WP
from src.rag.analysis_step import DEFENCE_LINE
from test_v79_19_40_53 import Judge, branch, vlogged  # noqa: F401 -- fixture
from test_v79_19_40_55 import pnote

ROOT = Path(__file__).resolve().parent.parent


def _ev(seen, event):
    return [d for e, d in seen if e == event]


# --- Repair 1: the VALUTAZIONE section ---------------------------------------------------------------------------------

PLAN = {"outcomes": [{"lead": "1385 c.c.", "label": "Recesso", "facts": [], "companions": []},
                     {"lead": "1453 c.c.", "label": "Risoluzione", "facts": [], "companions": []}],
        "order_by": [], "move": ""}
MD = ("## ESITO 1 — Recesso — art. 1385 c.c.\nIl recesso è fondato.\n\n"
      "## ESITO 2 — Risoluzione — art. 1453 c.c.\nCondizionato.\n\n")
BOLD = ("**ESITO 1 — Recesso — art. 1385 c.c.**\nIl recesso è fondato.\n\n"
        "**ESITO 2 — Risoluzione — art. 1453 c.c.**\nCondizionato.\n\n")
# invented texts in the shapes the writer gives: each fails on .63 and holds a VALUTAZIONE section citing art. 1385
NOW_PASSING = {
    "a bold label alone under a «#» heading": MD + "## VALUTAZIONE\n**Esito più solido:**\nIl recesso ex art. 1385 "
                                                  "c.c. è oggi il più solido.\n",
    "two bold labels": MD + "## VALUTAZIONE\n**Esito più solido**\nIl recesso.\n\n**Fatti mancanti da accertare**\nLa "
                            "scadenza del termine; resta fermo l'art. 1385 c.c.\n",
    "a bold heading, a bold label": BOLD + "**VALUTAZIONE**\n**Esito più solido:**\nIl recesso, articolo 1385 c.c.\n\n"
                                           "MOSSA DALLA POSIZIONE: recedere.\n",
    "«#» and bold together": MD + "### **VALUTAZIONE**\n**Fatti mancanti…**\nIl termine. Più solido il recesso (art. "
                                  "1385 c.c.).\n",
    "«#», bold and a colon": MD + "### **Valutazione:**\nIl recesso ex art. 1385 c.c. è il più solido.\n",
    "the word alone with a colon": BOLD + "Valutazione:\n**Esito più solido:**\nIl recesso, art. 1385 c.c.\n",
    "a numbered bold heading": "**1. ESITO 1 — Recesso — art. 1385 c.c.**\nTesto.\n\n**3. VALUTAZIONE**\n**Esito più "
                               "solido:**\nartt. 1385 e 1386 c.c.\n",
}
FAILING = {
    "no such section": MD + "## Conclusioni\nIl recesso ex art. 1385 c.c.\n",
    "another article only": MD + "## VALUTAZIONE\n**Esito più solido:**\nLa risoluzione ex art. 1453 c.c.\n",
    "the article after the section": MD + "## VALUTAZIONE\nPiù solido il primo esito.\n\n## Altri articoli "
                                          "considerati\nart. 1385 c.c.\n",
    "the article under «Mossa consigliata»": BOLD + "**VALUTAZIONE**\nPiù solido il primo esito.\n\nMossa "
                                                    "consigliata\nRecedere ex art. 1385 c.c.\n",
}


@pytest.mark.parametrize("name", sorted(NOW_PASSING))
def test_a_section_with_bold_labels_inside_passes(name):
    assert WP.assessment_found(NOW_PASSING[name], PLAN), name


@pytest.mark.parametrize("name", sorted(FAILING))
def test_no_section_or_another_article_fails(name):
    assert not WP.assessment_found(FAILING[name], PLAN), name


def test_the_section_ends_at_the_next_section_and_keeps_its_labels():
    sec = WP.assessment_section(NOW_PASSING["two bold labels"])
    assert sec.startswith("## VALUTAZIONE") and "**Fatti mancanti da accertare**" in sec and "1385 c.c." in sec
    sec = WP.assessment_section(MD + "## VALUTAZIONE\nTesto.\n\n## Altri articoli considerati\nart. 9 c.c.\n")
    assert "Altri articoli" not in sec


@pytest.mark.parametrize("cited, lead", [("artt. 56 e 575 c.p.", "575 c.p."), ("articolo 2052 c.c.", "2052 c.c."),
                                         ("art. 671 c.p.c.", "671 c.p.c.")])
def test_the_opinion_s_citation_reader(cited, lead):
    plan = {**PLAN, "outcomes": [{**PLAN["outcomes"][0], "lead": lead}]}
    assert WP.assessment_found(f"## VALUTAZIONE\n**Esito più solido:**\nSi applica l'{cited}.\n", plan)


def test_still_one_reask_at_most(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    calls = []

    def call(messages, limit):
        calls.append(messages)
        return MD + "## VALUTAZIONE\n**Esito più solido:**\nLa risoluzione (art. 1453 c.c.).\n"
    msgs = [SystemMessage(content="s"), HumanMessage(content="h")]
    got = WP.run_check(PLAN, FAILING["another article only"], msgs, 100, call)
    assert len(calls) == 1 and got["reasked"] and got["assessment_found"] is False
    calls.clear()
    got = WP.run_check(PLAN, NOW_PASSING["a bold label alone under a «#» heading"], msgs, 100, call)
    assert not calls and got["assessment_found_first"] is True and not got["reasked"]


# --- Part 2: NOTE_DEFENCE_GENERAL --------------------------------------------------------------------------------------

S1 = "Zeta ha versato nel caffè di Omega una polvere che credeva veleno."      # invented
S2 = "La polvere era zucchero a velo."                                          # invented
SENTS = [{"id": "S1", "text": S1, "source": "caso"}, {"id": "S2", "text": S2, "source": "caso"}]
NOTE = pnote("inidonea", [["575 c.p."]], "Azione inidonea (nota inventata)", ["La sostanza versata era innocua SI:S2"],
             lead=["49 c.p."], fetch=["575 c.p."])


def _norm(a, fit="si", **more):
    return {"article": a, "rubrica": f"Rubrica {a}", "text": f"Testo dell'art. {a}.", "elements": [], "periods": [],
            "fit": fit, "remedy": False, **more}


def _inp(charge="", side="difesa", general=("49 c.p.",), fit575="si"):
    """An invented penal input: 575 and 56 c.p. offered, the general-part articles marked as analysis_step marks an
    accused's (difesa_generale); a settled charge 575 c.p. when charge is given (its fit «no» verified with fit575)."""
    norms = [_norm("575 c.p.", fit=fit575, **({"fit_no_verified": True} if fit575 == "no" else {})), _norm("56 c.p.")] \
        + [_norm(a, difesa_generale=True) for a in general]
    return {"frame": {}, "norms": norms, "graded": [{"article": n["article"], "grade": 3} for n in norms],
            "places": {}, "settled_charge": charge, "institution_claim": {}, "contract_type": {},
            "sentences": [dict(s) for s in SENTS], "questions": [], "side": side, "claimant": False, "charge": charge,
            "charge_hypothesis": "575 c.p."}


def _state():
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "text": f"{S1} {S2}"}


@pytest.fixture
def notes_on(monkeypatch):
    for k, v in (("DISTINCTION_NOTES", "all"), ("NOTE_FACTS_EACH", "true")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(DN, "_facts_call", Judge())
    monkeypatch.setattr(DN, "case_rito", lambda st: "penale")
    monkeypatch.setattr(DN, "notes", lambda: [dict(NOTE)])


@pytest.fixture
def general(notes_on, monkeypatch):
    monkeypatch.setenv("NOTE_DEFENCE_GENERAL", "true")


def _excluded(inp):
    cands, _ = LS.line_candidates(inp)
    return json.dumps([{"id": c["id"], "ruolo": "esclusa", "perche": "x"} for c in cands])


def _step(inp, reply):
    return LS.analyse(inp, call=lambda m, k: reply)


def test_the_switch_defaults_off_and_needs_note_lead(monkeypatch):
    assert not DN.defence_general_on() and DN.DEFENCE_GENERAL_FLAG == "NOTE_DEFENCE_GENERAL"
    monkeypatch.setenv("NOTE_DEFENCE_GENERAL", "true")
    assert DN.defence_general_on()
    monkeypatch.setenv("NOTE_LEAD", "false")
    assert not DN.defence_general_on()


def test_off_the_general_part_lead_is_kept_out_and_the_step_falls_back(notes_on, vlogged):  # noqa: F811
    inp = _inp()
    out = DN.apply(_state(), inp)
    assert "defence_lead" not in out and "defence_lead" not in inp["distinction"]
    got = _step(inp, _excluded(inp))
    assert got["status"] == "malformed" and got["line_step"]["fallback"]
    assert not (got["analysis"] or {}).get(DEFENCE_LINE) and not _ev(vlogged, LS.NOTE_DEFENCE_EVENT)


def test_an_accused_no_linea_in_the_reply_the_note_s_article_is_the_defence_line(general, vlogged):  # noqa: F811
    st, inp = _state(), _inp()
    out = DN.apply(st, inp)
    assert out["defence_lead"] == {"article": "49 c.p.", "note": "inidonea", "branch": None}
    assert inp["distinction"]["defence_lead"] == out["defence_lead"] and "49 c.p." not in (out.get("lead") or [])
    assert "49 c.p." in out["writer"] and "49 c.p." not in (out.get("lead_not_held") or {})
    assert all(c["article"] != "49 c.p." for c in LS.line_candidates(inp)[0])          # never a C candidate
    got = _step(inp, _excluded(inp))
    assert got["status"] == "ok" and not got["line_step"]["fallback"]
    a = got["analysis"]
    assert a["linea_principale"] is None and a[DEFENCE_LINE]["articolo"] == "49 c.p."
    assert a[DEFENCE_LINE]["stato"] == "verificata" and a[DEFENCE_LINE]["candidato"] == LS.NOTE_DEFENCE_ID
    rec = _ev(vlogged, LS.NOTE_DEFENCE_EVENT)
    assert rec == [{"article": "49 c.p.", "note": "inidonea", "branch": None, "charge": "", "reply_had_line": False}]
    assert got["line_step"]["note_defence"] == rec[0] and got["line_step"]["defence"] == "49 c.p."
    verified = {"status": "ok", "penal": True, "analysis": a}
    assert MU.client_line(verified) == ("49 c.p.", MU.LINE_HOW_DEFENCE)
    # the lead not exposed (no «linea»): the defence line is the client's all the same, under the switch only
    assert MU.client_line(verified, {"no_lead_exposure": {"why": "no_lead"}}) == ("49 c.p.", MU.LINE_HOW_DEFENCE)


def test_the_same_with_a_stated_charge_the_charge_is_the_linea(general, vlogged):  # noqa: F811
    inp = _inp(charge="575 c.p.", fit575="no")
    DN.apply(_state(), inp)
    got = _step(inp, _excluded(inp))
    a = got["analysis"]
    assert got["status"] == "ok" and not got["line_step"]["fallback"]
    assert a["linea_principale"]["articolo"] == "575 c.p." and a[DEFENCE_LINE]["articolo"] == "49 c.p."
    assert _ev(vlogged, LS.NOTE_DEFENCE_EVENT)[0]["charge"] == "575 c.p."
    assert [(r["article"], r["ruolo"]) for r in got["line_step"]["roles"]][0] == ("575 c.p.", LS.LINEA)   # the trace
    assert MU.client_line({"status": "ok", "penal": True, "analysis": a}) == ("49 c.p.", MU.LINE_HOW_DEFENCE)


def test_a_valid_linea_stays_and_the_note_s_article_is_added(general, vlogged):  # noqa: F811
    inp = _inp()
    DN.apply(_state(), inp)
    cands, _ = LS.line_candidates(inp)
    c575 = next(c["id"] for c in cands if c["article"] == "575 c.p.")
    got = _step(inp, json.dumps([{"id": c575, "ruolo": "linea", "perche": "il fatto contestato"}]))
    a = got["analysis"]
    assert got["status"] == "ok" and a["linea_principale"]["articolo"] == "575 c.p."
    assert a[DEFENCE_LINE]["articolo"] == "49 c.p." and _ev(vlogged, LS.NOTE_DEFENCE_EVENT)[0]["reply_had_line"]


def test_a_defence_the_reply_named_gives_way(general, vlogged):  # noqa: F811
    cands = [{"id": "C1", "article": "575 c.p.", "rubrica": "", "grade": 3, "road": "r"},
             {"id": "C2", "article": "56 c.p.", "rubrica": "", "grade": 3, "road": "r"}]
    got = LS.check_roles([{"id": "C1", "ruolo": "linea", "perche": ""}, {"id": "D1", "ruolo": "linea difensiva",
                                                                         "perche": "x"}],
                         cands, [], [{"id": "D1", "article": "52 c.p.", "rubrica": ""}], note_defence=True)
    inp = {**_inp(), "distinction": {"defence_lead": {"article": "49 c.p.", "note": "inidonea", "branch": None}}}
    a, rec, got = LS.note_defence(inp, got, cands, [], [{"id": "D1", "article": "52 c.p.", "rubrica": ""}], "")
    assert a[DEFENCE_LINE]["articolo"] == "49 c.p." and rec["displaced"] == [{"id": "D1", "article": "52 c.p."}]
    assert all(r["ruolo"] != LS.DIFENSIVA for r in got["roles"])


def test_a_failed_step_keeps_the_note_s_defence_line(general, vlogged):  # noqa: F811
    inp = _inp()
    DN.apply(_state(), inp)
    got = _step(inp, "non è JSON")
    assert got["line_step"]["fallback"] and got["analysis"][DEFENCE_LINE]["articolo"] == "49 c.p."
    rec = _ev(vlogged, LS.NOTE_DEFENCE_EVENT)[0]
    assert rec["step"] == got["status"] and rec["charge"] == "" and not rec["reply_had_line"]


def test_check_roles_without_the_flag_still_wants_one_linea():
    cands = [{"id": "C1", "article": "575 c.p.", "rubrica": "", "grade": 3, "road": "r"}]
    with pytest.raises(ValueError, match="0 linee valide"):
        LS.check_roles([{"id": "C1", "ruolo": "esclusa", "perche": ""}], cands, [])
    assert LS.check_roles([{"id": "C1", "ruolo": "esclusa", "perche": ""}], cands, [], note_defence=True)["no_line"]


@pytest.mark.parametrize("why, side", [("a victim", "parte_civile"), ("a claimant", "attore")])
def test_not_an_accused_no_change(general, vlogged, why, side):  # noqa: F811
    inp = _inp(side=side)
    out = DN.apply(_state(), inp)
    assert "defence_lead" not in out and "defence_lead" not in inp["distinction"], why
    assert not _ev(vlogged, LS.NOTE_DEFENCE_EVENT)


def test_a_civil_case_no_change(general, monkeypatch, vlogged):  # noqa: F811
    monkeypatch.setattr(DN, "case_rito", lambda st: "civile")
    civil = pnote("civile", [["1385 c.c."]], "Caparra", ["La caparra fu versata SI:S1"], rito=["civile"],
                  lead=["1385 c.c."])
    monkeypatch.setattr(DN, "notes", lambda: [civil])
    inp = {**_inp(side="attore"), "norms": [_norm("1385 c.c.")], "graded": [{"article": "1385 c.c.", "grade": 3}],
           "charge_hypothesis": ""}
    out = DN.apply(_state(), inp)
    assert "defence_lead" not in out and out.get("lead") == ["1385 c.c."]


def test_a_general_part_lead_not_listed_stays_as_today_and_is_logged(general, monkeypatch):
    assert not LS.defence_listed("61 c.p.")
    monkeypatch.setattr(DN, "notes", lambda: [{**NOTE, "lead": ["61 c.p."]}])
    inp = _inp(general=("61 c.p.",))
    out = DN.apply(_state(), inp)
    assert "defence_lead" not in out
    assert out["defence_not_listed"] == [{"article": "61 c.p.", "note": "inidonea", "branch": None}]
    monkeypatch.delenv("NOTE_DEFENCE_GENERAL")
    off = DN.apply(_state(), _inp(general=("61 c.p.",)))
    assert {k: v for k, v in out.items() if k != "defence_not_listed"} == off


def test_with_authority_only_a_note_at_fix_or_bound(general, monkeypatch):
    monkeypatch.setenv("NOTE_AUTHORITY", "true")
    monkeypatch.setattr(DN, "levels_for", lambda state, applied: {"inidonea": {"level": DN.GUIDE}})
    out = DN.apply(_state(), _inp())
    assert "defence_lead" not in out
    monkeypatch.setattr(DN, "levels_for", lambda state, applied: {"inidonea": {"level": DN.FIX}})
    assert DN.apply(_state(), _inp())["defence_lead"]["article"] == "49 c.p."
    # a note at bound: two branches met, their leads bound the line (NOTE_BRANCHES, NOTE_BRANCH_BOUND)
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    monkeypatch.setenv("NOTE_BRANCH_BOUND", "true")
    two = {**NOTE, "lead": [], "fetch": ["575 c.p.", "49 c.p.", "56 c.p."],
           "branches": [branch("inidonea", ["La sostanza era innocua SI:S2"], "49 c.p."),
                        branch("tentativo", ["La sostanza fu versata SI:S1"], "56 c.p.")]}
    monkeypatch.setattr(DN, "notes", lambda: [two])
    monkeypatch.setattr(DN, "levels_for", lambda state, applied: {"inidonea": {"level": DN.BOUND}})
    out = DN.apply(_state(), _inp())
    assert out["defence_lead"] == {"article": "49 c.p.", "note": "inidonea", "branch": "inidonea"}
    assert "49 c.p." not in (out.get("bound") or [])
    monkeypatch.setattr(DN, "levels_for", lambda state, applied: {"inidonea": {"level": DN.RECOMMEND}})
    assert "defence_lead" not in DN.apply(_state(), _inp())


def test_the_defence_lead_is_no_lead_that_cannot_be_held(general, monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    one = {**NOTE, "lead": [], "fetch": ["575 c.p.", "49 c.p.", "56 c.p."],
           "branches": [branch("inidonea", ["La sostanza era innocua SI:S2"], "49 c.p."),
                        branch("tentativo", ["La sostanza era veleno"], "56 c.p.")]}
    monkeypatch.setattr(DN, "notes", lambda: [one])

    def why_not_held():
        st = _state()
        out = DN.apply(st, _inp())
        return out, ((st.get(DN.BRANCHES_KEY) or {}).get("held") or {}).get("why_not_held") or {}
    out, why = why_not_held()
    assert out["defence_lead"] == {"article": "49 c.p.", "note": "inidonea", "branch": "inidonea"} and not why
    monkeypatch.delenv("NOTE_DEFENCE_GENERAL")
    out, why = why_not_held()
    assert "defence_lead" not in out and why == {"49 c.p.": LS.LEAD_RULE_NON_OFFENCE}        # .63: kept out


# the plan (PLAN_ASSESSED): the defence line first, the charge «tesi dell'accusa» second

def _plan_state(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_ASSESSED", "true")
    monkeypatch.setattr(SA, "applied_notes", lambda state: [])
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: [])
    monkeypatch.setattr(WP, "accused", lambda state: True)
    return {"lang": "it", "sentences": [dict(s) for s in SENTS]}


def _verified(lead="575 c.p."):
    return {"status": "ok", "penal": True,
            "analysis": {"linea_principale": {"articolo": lead, "stato": "verificata"} if lead else None,
                         DEFENCE_LINE: {"articolo": "49 c.p.", "stato": "verificata", "candidato": LS.NOTE_DEFENCE_ID},
                         "side": "difesa"}}


def test_the_plan_puts_the_defence_line_first_and_the_charge_second(general, monkeypatch):
    st = _plan_state(monkeypatch)
    plan = WP.build(st, _verified(), [])
    assert [(o["lead"], o["label"]) for o in plan["outcomes"]] == [("49 c.p.", WP.LINE_LABEL_DEFENCE),
                                                                     ("575 c.p.", WP.LINE_LABEL_ACCUSED)]
    assert plan["first_is_line"] is True and plan["outcomes"][1]["standing"]["state"] != WP.STANDING_NONE
    assert WP.assessment_found("## VALUTAZIONE\n**Esito più solido:**\nart. 49 c.p.\n", plan)
    assert not WP.assessment_found("## VALUTAZIONE\n**Esito più solido:**\nart. 575 c.p.\n", plan)


def test_the_plan_reads_an_accused_from_the_step_s_side_too(general, monkeypatch):
    st = _plan_state(monkeypatch)
    monkeypatch.setattr(WP, "accused", lambda state: False)          # no settled role: the step's side decides
    plan = WP.build(st, _verified(), [])
    assert plan["outcomes"][0]["label"] == WP.LINE_LABEL_DEFENCE
    other = _verified()
    other["analysis"]["side"] = "neutro"
    assert WP.build(st, other, [])["outcomes"][0]["label"] == WP.LINE_LABEL["main"]


def test_the_plan_with_no_linea_has_the_defence_line_alone(general, monkeypatch):
    st = _plan_state(monkeypatch)
    plan = WP.build(st, _verified(lead=""), [])
    assert [(o["lead"], o["label"]) for o in plan["outcomes"]] == [("49 c.p.", WP.LINE_LABEL_DEFENCE)]


def test_the_plan_without_the_switch_is_63_s(notes_on, monkeypatch):
    st = _plan_state(monkeypatch)
    plan = WP.build(st, _verified(), [])
    assert [(o["lead"], o["label"]) for o in plan["outcomes"]] == [("49 c.p.", WP.LINE_LABEL["main"])]


# --- Part 3: NOTES_PER_CALL --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, want", [(None, 4), ("", 4), ("1", 1), ("4", 4), ("8", 8), ("0", 4), ("9", 4),
                                       ("tre", 4), ("2.5", 4)])
def test_the_setting(monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv("NOTES_PER_CALL", raising=False)
    else:
        monkeypatch.setenv("NOTES_PER_CALL", raw)
    assert DN.each_batch() == want


class Count:
    """The fact call faked: every fact on S1, the notes each call judged counted."""

    def __init__(self):
        self.sizes = []

    def __call__(self, messages, max_tokens):
        h = messages[-1].content
        blocks = h.split("\n\n[")[1:]
        self.sizes.append((len(blocks), max_tokens))
        out = []
        for block in blocks:
            obj = {"nota": re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)}
            for key, _ in re.findall(r"^([FN]\d) (.+)$", block, re.MULTILINE):
                obj[key] = "no" if key.startswith("N") else "S1"
            out.append(obj)
        return json.dumps(out)


@pytest.mark.parametrize("raw, sizes", [(None, [4, 4]), ("1", [1] * 8), ("4", [4, 4]), ("8", [8])])
def test_that_many_notes_a_call(notes_on, monkeypatch, raw, sizes):
    if raw is None:
        monkeypatch.delenv("NOTES_PER_CALL", raising=False)
    else:
        monkeypatch.setenv("NOTES_PER_CALL", raw)
    eight = [pnote(f"n{i}", [["575 c.p."]], f"Nota {i}", [f"Fatto inventato {i}"]) for i in range(8)]
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in eight])
    count = Count()
    monkeypatch.setattr(DN, "_facts_call", count)
    DN.apply(_state(), _inp())
    assert sorted(n for n, _ in count.sizes) == sorted(sizes)
    for n, tokens in count.sizes:            # the reply's budget follows the batch, as before
        assert tokens == DN.EACH_TOKENS[0] + DN.EACH_TOKENS[1] * n


def test_the_run_record_lists_the_setting(monkeypatch):
    monkeypatch.setenv("NOTES_PER_CALL", "2")
    assert RR.settings()["NOTES_PER_CALL"] == 2


def test_the_selftest_sets_the_setting_for_its_process():
    src = (ROOT / "scripts" / "notes_selftest.py").read_text(encoding="utf-8")
    assert "dn.EACH_BATCH = max(1, int(batch))" in src and "os.environ[dn.PER_CALL_SETTING] = str(int(batch))" in src


# --- docs ---------------------------------------------------------------------------------------------------------------

def test_the_flags_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `NOTE_DEFENCE_GENERAL` | false |" in flags and "| `NOTES_PER_CALL` | `4` |" in flags
    assert "79.19.40.64" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in (WP.LINE_LABEL_DEFENCE, LS.NOTE_DEFENCE_ROAD):
        assert text in copy
